"""Why each core atom of the hybrid ligand of an edge is in the hot region of ``sampling.rest2.region: perturbed``,
for the prepared edges of a run: which part of the rule (:func:`cufep.rbfe.hybrid.perturbed_atoms`) names it. Numbers,
without a verdict. Reads only; nothing is run but single energies on the Reference platform.

The reasons, from the two prepared ligands in the atoms of the hybrid (the rule itself is not called for them, so the
set of hot atoms the reasons give is held against the one the hybrid has, and a difference is printed):

* ``unique``: a bonded term (a bond or a constraint, an angle, a torsion with a force constant) with a unique atom;
* ``bond``, ``angle``: a bond or an angle among core atoms that the ligands do not both have with the same parameters;
* a torsion among core atoms that the ligands do not both have (as many times, in the orders of its atoms that
  the rule takes for one term, :func:`cufep.rbfe.hybrid.same_torsion`):
  ``torsion, other order``: the other ligand has a term of the same four atoms with the same periodicity, phase and
  force constant, its atoms in an order the rule does not take for the same term; ``torsion, other parameters``: the
  other ligand has terms of the same four atoms, none with these parameters; ``torsion, one ligand``: the other ligand
  has no term of these four atoms;
* ``lj``: other Lennard-Jones parameters in the two ligands.

For the torsions of ``other order`` the energy of those terms as A lists them and as B lists them is compared on the
prepared structure and on copies of it with every atom of the ligand displaced (normal, 0.01 nm), to see whether the
two listings are one function of the coordinates.

    scripts/in_docker.sh python spikes/m51_why_core_atoms_are_hot.py runs/rbfe_bench_a2a_957a9cf [OUT.json] [EDGE ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

DISPLACED_COPIES = 200
DISPLACEMENT_NM = 0.01


def terms_of(system, to_hybrid: dict, ligand: set[int]) -> dict:
    """The bonded terms and the Lennard-Jones of the ligand of one end System, in atoms of the hybrid."""
    import openmm as mm
    import openmm.unit as u

    out = {"bonds": {}, "angles": {}, "torsions": [], "lj": {}}
    for k in range(system.getNumConstraints()):
        i, j, d = system.getConstraintParameters(k)
        if i in ligand and j in ligand:
            out["bonds"][tuple(sorted((to_hybrid[i], to_hybrid[j])))] = (
                "constraint", round(d.value_in_unit(u.nanometer), 12))
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for k in range(force.getNumBonds()):
                i, j, r0, kk = force.getBondParameters(k)
                if i in ligand and j in ligand:
                    out["bonds"][tuple(sorted((to_hybrid[i], to_hybrid[j])))] = (
                        round(r0.value_in_unit(u.nanometer), 12), round(kk._value, 12))
        elif isinstance(force, mm.HarmonicAngleForce):
            for k in range(force.getNumAngles()):
                i, j, m, t0, kk = force.getAngleParameters(k)
                if {i, j, m} <= ligand:
                    a, c = to_hybrid[i], to_hybrid[m]
                    out["angles"][(min(a, c), to_hybrid[j], max(a, c))] = (round(t0._value, 12), round(kk._value, 12))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for k in range(force.getNumTorsions()):
                i, j, m, n, per, phase, kk = force.getTorsionParameters(k)
                if {i, j, m, n} <= ligand:
                    out["torsions"].append((tuple(to_hybrid[x] for x in (i, j, m, n)), int(per),
                                            round(phase._value, 12), round(kk._value, 12)))
        elif isinstance(force, mm.NonbondedForce):
            for i in ligand:
                _q, sigma, epsilon = force.getParticleParameters(i)
                out["lj"][to_hybrid[i]] = (round(sigma._value, 12), round(epsilon._value, 12))
    return out


def either_way(term: tuple) -> tuple:
    """The key of a torsion under which the rule holds the terms of the two ligands against each other
    (:func:`cufep.rbfe.hybrid.same_torsion`)."""
    from cufep.rbfe.hybrid import same_torsion

    return same_torsion(*term)


def reasons_of(a: dict, b: dict, core: set[int], unique: set[int]) -> tuple[dict[int, set[str]], dict]:
    """For every core atom the parts of the rule that name it, and the torsions of ``other order`` of each ligand."""
    why: dict[int, set[str]] = {}

    def name(atoms, reason: str) -> None:
        for i in atoms:
            if i in core:
                why.setdefault(i, set()).add(reason)

    for end in (a, b):
        for atoms in (*end["bonds"], *end["angles"], *(t[0] for t in end["torsions"] if t[3] != 0.0)):
            if set(atoms) & unique:
                name(atoms, "unique")
    for kind in ("bonds", "angles"):
        for atoms in set(a[kind]) | set(b[kind]):
            if set(atoms) <= core and a[kind].get(atoms) != b[kind].get(atoms):
                name(atoms, kind[:-1])
    among_core = {end_name: [t for t in end["torsions"] if set(t[0]) <= core and t[3] != 0.0]
                  for end_name, end in (("a", a), ("b", b))}
    counted = {end_name: Counter(either_way(t) for t in terms) for end_name, terms in among_core.items()}
    other_order = {"a": [], "b": []}
    for mine, other in (("a", "b"), ("b", "a")):
        of_the_other = {}
        for atoms, per, phase, kk in among_core[other]:
            of_the_other.setdefault(frozenset(atoms), []).append((atoms, per, phase, kk))
        for term in among_core[mine]:
            if counted[mine][either_way(term)] == counted[other][either_way(term)]:
                continue
            atoms, per, phase, kk = term
            same_atoms = of_the_other.get(frozenset(atoms), [])
            if any((p, f, k) == (per, phase, kk) for _atoms, p, f, k in same_atoms):
                name(atoms, "torsion, other order")
                other_order[mine].append(term)
            elif same_atoms:
                name(atoms, "torsion, other parameters")
            else:
                name(atoms, "torsion, one ligand")
    for i in core:
        if a["lj"].get(i) != b["lj"].get(i):
            name([i], "lj")
    return why, other_order


def energies_of(terms: list[tuple], positions: np.ndarray) -> np.ndarray:
    """The energy (kJ/mol) of periodic torsions on every configuration of ``positions`` (copies x atoms x 3)."""
    import openmm as mm
    import openmm.unit as u

    system = mm.System()
    for _atom in range(positions.shape[1]):
        system.addParticle(1.0)
    force = mm.PeriodicTorsionForce()
    for atoms, per, phase, kk in terms:
        force.addTorsion(*atoms, per, phase, kk)
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    out = []
    for x in positions:
        context.setPositions(x)
        out.append(context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    return np.array(out)


def main(run_dir: str, out: str | None = None, *edges: str) -> None:
    import openmm as mm

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.prep import load_end_states

    run = Path(run_dir)
    data = yaml.safe_load((run / "resolved_config.yaml").read_text())
    data.setdefault("sampling", {}).setdefault("rest2", {})["region"] = "perturbed"
    data["sampling"]["rest2"].pop("residues", None)
    rcfg = RbfeConfig.model_validate(data)
    rows, total = [], Counter()
    print("| edge | atoms of the ligand | hot | hot core atoms | by a unique atom | else by a bond or an angle | "
          "else by a torsion of other parameters or of one ligand | else by Lennard-Jones | left: by a torsion in "
          "another order alone | those torsions: largest difference of the two listings (kJ/mol) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for edge_dir in sorted(p for p in (run / "edges").iterdir() if (p / "prep" / "prep.json").exists()):
        if edges and edge_dir.name not in edges:
            continue
        end = load_end_states(edge_dir, "solvent")
        hybrid = build_leg(rcfg, edge_dir, "solvent").hybrid
        core, unique = set(hybrid.core), set(hybrid.unique_old) | set(hybrid.unique_new)
        of_a = terms_of(mm.XmlSerializer.deserialize(end["a"]["system_xml"]), hybrid.a_to_hybrid,
                        {int(i) for i in end["a"]["ligand"]})
        of_b = terms_of(mm.XmlSerializer.deserialize(end["b"]["system_xml"]), hybrid.b_to_hybrid,
                        {int(j) for j in end["b"]["ligand"]})
        why, other_order = reasons_of(of_a, of_b, core, unique)
        hot_core = set(hybrid.rest2_ligand_atoms) & core
        if set(why) != hot_core:
            print(f"{edge_dir.name}: the reasons name {sorted(set(why) - hot_core)} beyond the hot core atoms of the "
                  f"hybrid and miss {sorted(hot_core - set(why))}")
        # each hot core atom under the first reason that names it, in this order
        order = ("unique", "bond", "angle", "torsion, other parameters", "torsion, one ligand", "lj",
                 "torsion, other order")
        first = Counter(next(r for r in order if r in why[i]) for i in why)
        difference = None
        if other_order["a"] or other_order["b"]:
            rng = np.random.default_rng(20261130)
            x = np.asarray(hybrid.positions, dtype=float)
            copies = np.repeat(x[None], DISPLACED_COPIES + 1, axis=0)
            ligand = np.asarray(sorted(hybrid.ligand_atoms), dtype=np.int64)
            copies[1:, ligand] += rng.normal(0.0, DISPLACEMENT_NM, size=(DISPLACED_COPIES, len(ligand), 3))
            difference = float(np.max(np.abs(energies_of(other_order["a"], copies)
                                             - energies_of(other_order["b"], copies))))
        row = {"edge": edge_dir.name, "ligand_atoms": len(hybrid.ligand_atoms),
               "hot_atoms": len(hybrid.rest2_ligand_atoms), "hot_core_atoms": len(hot_core),
               "first_reason": dict(first), "reasons": {int(i): sorted(r) for i, r in sorted(why.items())},
               "torsions_in_another_order": {k: len(v) for k, v in other_order.items()},
               "largest_difference_of_the_listings_kj_mol": difference}
        rows.append(row)
        total.update(first)
        by_torsion = first["torsion, other parameters"] + first["torsion, one ligand"]
        print(f"| {row['edge']} | {row['ligand_atoms']} | {row['hot_atoms']} | {row['hot_core_atoms']} | "
              f"{first['unique']} | {first['bond'] + first['angle']} | {by_torsion} | {first['lj']} | "
              f"{first['torsion, other order']} | {'-' if difference is None else f'{difference:.2e}'} |", flush=True)
    print("hot core atoms of all edges by the first reason that names them:", dict(total))
    if out and out != "-":
        Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
