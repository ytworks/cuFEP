"""Static P1 checks of the perturbed REST2 region on the saved w12 network.

    scripts/in_docker.sh python spikes/rbfe_rest2.py

The local w12 archive contains prep.json and results, without the prepared Systems. Rebuild the two ligands
from the original poses in a 3 nm cube. Verify digests, mappings and unmodified selections against both legs.
Use the same rebuilt Systems and coordinates for both selection rules. These are parameter checks, never
production preparations, samples or estimates of a free energy. Report ladders at the recorded lambdas,
including any extra windows. A changed ladder may lead to different windows when run afresh.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as unit
import yaml

from cufep.engine.protocol import rest2_scale_along_leg
from cufep.files import publish_text
from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield
from cufep.prep.ligand import assign_partial_charges, load_ligands
from cufep.rbfe.amides import amide_columns
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.mapping import constrained_bond_rule, kartograf_mapping
from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
from cufep.sampling.states import set_state

if __package__:
    from . import m51_why_core_atoms_are_hot as m51
else:
    import m51_why_core_atoms_are_hot as m51

LADDERS = [("linear", s) for s in (1.5, 2.0, 2.5, 3.0)] + [("geometric", s) for s in (2.5, 3.0)]


def ladder(windows, profile, peak):
    """The alternative states for *these* windows. Both physical endpoints must be unheated."""
    return [HybridState(x, rest2_scale_along_leg(["morph"], "morph", x, peak, ladder=profile)) for x in windows]


def single_points(hybrid, states):
    """Compare the reduced potentials used in exchange with direct Reference energies in kJ/mol."""
    ctx = mm.Context(hybrid.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(hybrid.positions)
    evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
    estimated = evaluator.reduced_potentials()[0] / evaluator.beta
    direct = []
    for state in states:
        set_state(ctx, state)
        direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    if not np.all(np.isfinite(direct)) or not np.all(np.isfinite(estimated)):
        raise ValueError("nonfinite single-point energy")
    return np.array(direct), float(np.max(np.abs(estimated - direct)))


def ligand_system(ligand, cfg, cache):
    assign_partial_charges(ligand, cfg.forcefield.ligand_charges, cache_dir=cache)
    topology, _ = ligand.to_openmm()
    topology.setPeriodicBoxVectors(np.eye(3) * 3 * unit.nanometer)
    ff = cfg.forcefield
    field = make_forcefield(ForceFieldSpec(protein=ff.protein, water=ff.water, ligand=ff.ligand), [ligand])
    spec = SystemSpec(cutoff_nm=cfg.dynamics.cutoff_nm, constraints=cfg.dynamics.constraints,
                      hydrogen_mass_amu=cfg.dynamics.hmr_mass_amu)
    return create_system(field, topology, spec)


def mapping(a, b, sa, sb, cfg, prep):
    """Check Kartograf before and after the constraint rule. Ligand and System indices coincide here."""
    raw = kartograf_mapping(a, b, cfg.mapping.settings())
    if {str(i): j for i, j in raw.items()} != prep["mapping_kartograf"]:
        raise ValueError(f"{a.name}~{b.name}: Kartograf differs from the saved mapping")
    maps = [{i: i for i in range(lig.n_atoms)} for lig in (a, b)]
    hydrogen = [set(m) - set(lig.heavy_atom_indices()) for m, lig in zip(maps, (a, b), strict=True)]
    kept = constrained_bond_rule(raw, sa, sb, *maps, *hydrogen)
    for leg in ("complex", "solvent"):
        if {str(i): j for i, j in kept.items()} != prep["legs"][leg]["mapping"]:
            raise ValueError(f"{a.name}~{b.name}: constrained mapping differs from {leg}")
    return kept


def compare_terms(sa, sb, original, normalized):
    """m51 on one common set of 201 configurations, before and after the selection change."""
    core = set(original.core)
    a = m51.terms_of(sa, original.a_to_hybrid, set(range(sa.getNumParticles())))
    b = m51.terms_of(sb, original.b_to_hybrid, set(range(sb.getNumParticles())))
    why, terms = m51.reasons_of(a, b, core, set(original.unique_old) | set(original.unique_new))
    difference = None
    if terms["a"] or terms["b"]:
        copies = np.repeat(original.positions[None], m51.DISPLACED_COPIES + 1, axis=0)
        rng = np.random.default_rng(20261130)
        copies[1:] += rng.normal(0, m51.DISPLACEMENT_NM, size=copies[1:].shape)
        difference = float(np.max(np.abs(m51.energies_of(terms["a"], copies) - m51.energies_of(terms["b"], copies))))
    hot = set(original.rest2_ligand_atoms)
    removed = hot - set(normalized.rest2_ligand_atoms)
    return {"original": len(hot), "normalized": len(normalized.rest2_ligand_atoms), "removed": sorted(removed),
            "m51_reasons": {i: sorted(r) for i, r in sorted(why.items())},
            "m51_reason_mismatch": sorted((hot & core) ^ set(why)),
            "other_order_only": sorted(i for i, r in why.items() if r == {"torsion, other order"}),
            "other_order_terms": {end: len(t) for end, t in terms.items()},
            "max_abs_order_difference_kj_mol": difference}


def saved_ladders(directory, row, original, normalized):
    for leg in ("solvent", "complex"):
        path = directory / "repeat_0" / leg
        record = json.loads((path / "result.json").read_text())["run"]["rest2"]
        schedule = yaml.safe_load((path / "schedule.yaml").read_text())
        windows = schedule["windows"]["morph"]
        scales = [s.rest2_scale for s in ladder(windows, "linear", 1.5)]
        if (record["region"] != "perturbed" or record["scale"] != 1.5 or record["hot_protein_atoms"]
                or record["ligand_atoms"] != len(original.ligand_atoms)
                or not np.allclose(record["scale_of_window"], scales, atol=1e-12, rtol=0)):
            raise ValueError(f"{path}: different baseline")
        row[f"saved_{leg}"] = record["hot_ligand_atoms"]
        hot = sorted(set(original.rest2_ligand_atoms) & set(original.core))
        # Solvent starts with ligand A. In complex the ligand is contiguous after the protein.
        saved = sorted(record["hot_core_atoms"])
        offset = saved[0] - hot[0] if leg == "complex" and hot and saved else 0
        row[f"core_offset_{leg}"] = offset
        row[f"core_matches_{leg}"] = [i + offset for i in hot] == saved
        for profile, peak in LADDERS:
            states = ladder(windows, profile, peak)
            effective = max(s.rest2_scale for s in states)
            for i, state in enumerate(states):
                yield {"target": row["target"], "edge": row["edge"], "leg": leg, "ladder": profile,
                       "peak": peak, "effective_peak": effective, "window": i, "lambda": state.lambda_hybrid,
                       "scale": state.rest2_scale, "selected_atoms": len(normalized.rest2_ligand_atoms),
                       "heated_atoms": len(normalized.rest2_ligand_atoms) if state.rest2_scale > 1 else 0}


def check_energies(original, normalized, windows):
    states = [s for profile, peak in LADDERS for s in ladder(windows, profile, peak)]
    reference, error = single_points(original, ladder(windows, "linear", 1.5))
    measured, error_new = single_points(normalized, states)
    return {"reference_points": len(reference), "normalized_points": len(measured),
            "max_abs_evaluator_difference_kj_mol": max(error, error_new),
            "max_abs_endpoint_difference_kj_mol": float(np.max(np.abs(
                measured.reshape(len(LADDERS), -1)[:, [0, -1]] - reference[[0, -1]])))}


def check_target(target, run, cache, ladders):
    cfg = RbfeConfig.model_validate(yaml.safe_load((run / "resolved_config.yaml").read_text()))
    network = json.loads((run / "network.json").read_text())
    ligands = {lig.name: lig for lig in load_ligands(Path("benchmarks") / target / "ligands.sdf")}
    systems = {}
    rows = []
    for name_a, name_b in network["edges"]:
        edge = f"{name_a}~{name_b}"
        directory = run / "edges" / edge
        prep = json.loads((directory / "prep" / "prep.json").read_text())
        made = prep["made_from"]
        a, b = ligands[name_a], ligands[name_b]
        if (made["ligand_a"] != a.digest() or made["ligand_b"] != b.digest()
                or made["forcefield"] != cfg.forcefield.model_dump(mode="json")
                or made["mapping"] != cfg.mapping.model_dump(mode="json")
                or any(getattr(cfg.dynamics, k) != v for k, v in made["dynamics"].items())):
            raise ValueError(f"{edge}: input or force field has changed")
        for ligand in (a, b):
            if ligand.name not in systems:
                systems[ligand.name] = ligand_system(ligand, cfg, cache)
        sa, sb = systems[a.name], systems[b.name]
        kept = mapping(a, b, sa, sb, cfg, prep)
        args = (sa, a.positions_nm(), range(a.n_atoms), sb, b.positions_nm(), range(b.n_atoms), kept)
        kwargs = dict(rest2=True, rest2_region="perturbed", **cfg.alchemy.model_dump())
        original = make_hybrid_system(*args, **kwargs)
        normalized = make_hybrid_system(*args, **kwargs, normalize_improper_order=True)
        row = {"target": target, "edge": edge, "core_atoms": len(kept),
               "ligand_atoms": len(original.ligand_atoms), **compare_terms(sa, sb, original, normalized)}
        row["amide_columns"] = amide_columns(a.to_rdkit(), b.to_rdkit(), kept)
        ladders.extend(saved_ladders(directory, row, original, normalized))
        if edge == "4a~4o":
            path = directory / "repeat_0" / "solvent" / "schedule.yaml"
            windows = yaml.safe_load(path.read_text())["windows"]["morph"]
            row["single_points"] = check_energies(original, normalized, windows)
        print(f"{target} {edge}: {row['saved_solvent']} saved, {row['original']} rebuilt, "
              f"{row['normalized']} normalized", flush=True)
        rows.append(row)
    return rows


def write_csv(path, rows, fields):
    contents = io.StringIO()
    writer = csv.DictWriter(contents, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    publish_text(path, contents.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("runs/rbfe_initial_3c78d37f317e/rbfe"))
    parser.add_argument("--charges", type=Path, default=Path("runs/rbfe_accuracy/charges"))
    parser.add_argument("--out", type=Path, default=Path("runs/rbfe_accuracy/rest2"))
    args = parser.parse_args()
    rows, ladders, counts = [], [], {}
    for target in ("a2a", "tyk2"):
        checks = check_target(target, args.records / target / "w12", args.charges / target / "cache", ladders)
        counts[target] = {"edges": len(checks), "changed": sum(r["original"] != r["normalized"] for r in checks),
                          "edges_with_amides": sum(bool(r["amide_columns"]) for r in checks),
                          "m51_mismatches": [r["edge"] for r in checks if r["m51_reason_mismatch"]
                                             or r["other_order_only"] != r["removed"]],
                          "baseline_mismatches": [r["edge"] for r in checks if any(
                              r["original"] != r[f"saved_{leg}"] or not r[f"core_matches_{leg}"]
                              for leg in ("complex", "solvent"))]}
        print(target, counts[target], flush=True)
        rows.extend(checks)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"source": str(args.records), "scope": "rebuilt ligand-only systems, no MD", "summary": counts,
              "configurations_per_torsion_check": m51.DISPLACED_COPIES + 1, "edges": rows}
    publish_text(args.out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_csv(args.out / "edges.csv", rows, ["target", "edge", "core_atoms", "ligand_atoms", "saved_complex",
                                           "saved_solvent", "original", "normalized", "removed",
                                           "core_matches_complex", "core_matches_solvent",
                                           "max_abs_order_difference_kj_mol"])
    write_csv(args.out / "ladders.csv", ladders, list(ladders[0]))


if __name__ == "__main__":
    main()
