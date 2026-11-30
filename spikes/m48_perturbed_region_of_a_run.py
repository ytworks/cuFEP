"""The hot atoms of ``sampling.rest2.region: perturbed`` in the prepared edges of a run: for each edge the hybrid of
its solvent leg is built with the region and with the whole ligand hot, and the numbers are printed without a
verdict: the atoms of the hybrid ligand, the hot ones (unique atoms and core atoms), the heavy atoms among the cold
ones, the largest difference of the charge of a cold atom between the two ligands, and the proper torsion terms
that REST2 scales with each region. Reads only.

    scripts/in_docker.sh python spikes/m48_perturbed_region_of_a_run.py runs/rbfe_bench_tyk2_957a9cf [OUT.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


def main(run_dir: str, out: str | None = None) -> None:
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.hybrid import CORE_PROPER_TORSION_FORCE_NAME
    from cufep.rbfe.leg import build_leg

    def scaled_torsions(hybrid) -> int:
        core = sum(f.getNumTorsions() for f in hybrid.system.getForces()
                   if f.getName() == CORE_PROPER_TORSION_FORCE_NAME)
        return hybrid.rest2_torsions + core

    run = Path(run_dir)
    data = yaml.safe_load((run / "resolved_config.yaml").read_text())
    sampling = data.get("sampling") or {}
    rest2 = sampling.get("rest2") or {}
    whole = RbfeConfig.model_validate({**data, "sampling": {**sampling, "rest2": {**rest2, "region": "ligand"}}})
    part = RbfeConfig.model_validate({**data, "sampling": {**sampling, "rest2": {**rest2, "region": "perturbed"}}})
    rows = []
    print("| edge | atoms of the hybrid ligand | hot | of them unique | hot core | cold | cold heavy atoms | largest "
          "charge difference of a cold atom (e) | proper torsion terms scaled: perturbed / whole ligand |")
    print("|---|---|---|---|---|---|---|---|---|")
    for edge_dir in sorted(path for path in (run / "edges").iterdir() if (path / "prep" / "prep.json").exists()):
        built = build_leg(part, edge_dir, "solvent")
        hybrid = built.hybrid
        ligand, hot = set(hybrid.ligand_atoms), set(hybrid.rest2_ligand_atoms)
        unique = set(hybrid.unique_old) | set(hybrid.unique_new)
        masses = {i: hybrid.system.getParticleMass(i)._value for i in ligand}
        # hydrogen has the mass of the mass repartitioning of the run, below that of any heavy atom of a ligand
        cold_heavy = sum(1 for i in ligand - hot if masses[i] > 5.0)
        row = {"edge": edge_dir.name, "ligand_atoms": len(ligand), "hot": len(hot), "unique": len(unique),
               "hot_core": len(hot - unique), "cold": len(ligand - hot), "cold_heavy": cold_heavy,
               "largest_charge_change_of_a_cold_atom_e": hybrid.rest2_cold_charge_change,
               "torsions_scaled": scaled_torsions(hybrid),
               "torsions_scaled_whole_ligand": scaled_torsions(build_leg(whole, edge_dir, "solvent").hybrid)}
        rows.append(row)
        print(f"| {row['edge']} | {row['ligand_atoms']} | {row['hot']} | {row['unique']} | {row['hot_core']} | "
              f"{row['cold']} | {row['cold_heavy']} | {row['largest_charge_change_of_a_cold_atom_e']:.3f} | "
              f"{row['torsions_scaled']} / {row['torsions_scaled_whole_ligand']} |", flush=True)
    share = [r["hot"] / r["ligand_atoms"] for r in rows]
    print(f"{len(rows)} edges; hot atoms of the ligand: {min(share):.0%} to {max(share):.0%} of its atoms; edges in "
          f"which every atom is hot: {sum(r['cold'] == 0 for r in rows)}")
    if out:
        Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
