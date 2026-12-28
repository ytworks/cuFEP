"""Explicit bonded metal centres. Chemistry and every coefficient come from the user's ffxml."""
from __future__ import annotations

import math
from collections import defaultdict

import openmm as mm
import openmm.unit as unit

from cufep.prep.protein import ProteinError, residue_key

# The first atom has to be a metal, independent of its assigned partial charge.
_NONMETALS = frozenset("H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Sb Te I Xe At Rn".split())


def atom_name(atom):
    chain, number, insertion = residue_key(atom.residue)
    return f"{chain.strip()}:{number}{insertion}:{atom.name}"


def resolve(topology, pairs, forcefield):
    """Resolve against one topology, never by atom order, nearest neighbour or element alone."""
    if not pairs:
        return []
    by_name = defaultdict(list)
    for atom in topology.atoms():
        by_name[atom_name(atom)].append(atom)

    def pick(name):
        if len(by_name[name]) != 1:
            raise ProteinError(f"coordination_bonds: expected exactly one atom named {name}")
        atom = by_name[name][0]
        residue = atom.residue.name
        if residue not in forcefield._cufep_user_templates:
            raise ProteinError(f"{name}: coordination requires a dedicated residue template for {residue}")
        template = forcefield._templates[residue]
        site = next((a for a in template.atoms if a.name == atom.name), None)
        if site is None or site.type not in forcefield._cufep_user_types:
            raise ProteinError(f"{name}: use an atom type defined in the supplied coordination ffxml")
        if atom.element is None or atom.element.atomic_number == 1:
            raise ProteinError(f"{name}: a coordination atom must be a heavy atom")
        return atom

    links, seen = [], set()
    for metal, donor in pairs:
        a, b = pick(metal), pick(donor)
        edge = frozenset((a.index, b.index))
        if edge in seen or a.residue == b.residue:
            raise ProteinError(f"{metal} and {donor}: need unique inter-residue coordination bonds")
        if len(list(a.residue.atoms())) != 1:
            raise ProteinError(f"{metal}: the metal must occupy its own single-atom residue")
        if a.element.symbol in _NONMETALS:
            raise ProteinError(f"{metal}: the first endpoint of each coordination bond must be a metal")
        links.append((a, b))
        seen.add(edge)
    return links


def peptide_donors(links, templates):
    """Dedicated donor templates with a peptide backbone and an explicit backbone junction."""
    names = set()
    for _, donor in links:
        template = templates[donor.residue.name]
        if ({"N", "CA", "C", "O"} <= {a.name for a in template.atoms}
                and any(template.atoms[j].name in ("N", "C") for j in template.externalBonds)):
            names.add(donor.residue.name)
    return names


def prepared_peptide_donors(topology):
    """Find the same donor residues after Modeller has copied the prepared topology.

    A peptide junction stays within its protein chain. Its coordinated metal occupies
    a separate single-atom residue. Test the actual bonds of each residue, never a
    globally registered residue name or the entire connected metal complex.
    """
    junctions, donors = set(), set()
    for a, b in topology.bonds():
        if a.residue is b.residue:
            continue
        if a.residue.chain is b.residue.chain:
            if {a.name, b.name} == {"C", "N"}:
                junctions.update((a.residue, b.residue))
            continue
        for metal, donor in ((a, b), (b, a)):
            if (metal.element is not None and metal.element.symbol not in _NONMETALS
                    and len(list(metal.residue.atoms())) == 1):
                donors.add(donor.residue)
    return {r for r in junctions & donors if {"N", "CA", "C", "O"} <= {a.name for a in r.atoms()}}


def verify_terms(system, neighbors, links):
    """Check proper torsion coverage across the new bonds and the 1–2 exclusions."""
    if not links:
        return
    edges = {tuple(sorted((a.index, b.index))) for a, b in links}
    torsions = set()
    for a, b in links:
        if neighbors[a.index].count(b.index) != 1:
            raise ProteinError(f"lost or duplicate metal bond {atom_name(a)} to {atom_name(b)}")
        for i, j in ((a.index, b.index), (b.index, a.index)):
            for k in neighbors[j]:
                if k == i:
                    continue
                for m in neighbors[k]:
                    if m not in (i, j):
                        torsions.add(min((i, j, k, m), (m, k, j, i)))
                for m in neighbors[i]:
                    if m not in (j, k):
                        torsions.add(min((m, i, j, k), (k, j, i, m)))
    for force in system.getForces():
        if isinstance(force, mm.PeriodicTorsionForce):
            for n in range(force.getNumTorsions()):
                i, j, k, m, _, _, amplitude = force.getTorsionParameters(n)
                k_torsion = amplitude.value_in_unit(unit.kilojoule_per_mole)
                if math.isfinite(k_torsion) and k_torsion != 0:
                    torsions.discard(min((i, j, k, m), (m, k, j, i)))
        if isinstance(force, mm.NonbondedForce):
            for n in range(force.getNumExceptions()):
                i, j, charge, _, epsilon = force.getExceptionParameters(n)
                if (charge.value_in_unit(unit.elementary_charge**2) == 0
                        and epsilon.value_in_unit(unit.kilojoule_per_mole) == 0):
                    edges.discard(tuple(sorted((i, j))))
    if edges:
        raise ProteinError(f"missing 1–2 nonbonded exclusion for coordination bond {min(edges)}")
    if torsions:
        raise ProteinError(f"missing periodic torsion across a coordination bond at atoms {min(torsions)}")
