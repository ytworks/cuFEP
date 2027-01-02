"""Whole, noncovalent molecules retained with the receptor in both end states."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import openmm.app as app

from cufep.prep.ligand import Ligand, assign_partial_charges
from cufep.prep.protein import WATER, ProteinError


def _standard_bonds(pdb, indices, orders):
    """PDB omits CONECT for standard residues. Use named bonds, never a distance search."""
    from rdkit import Chem

    library = Chem.MolFromSequence("ACDEFGHIKLMNPQRSTVWY")
    Chem.Kekulize(library, clearAromaticFlags=True)
    standard = {}
    for bond in library.GetBonds():
        left, right = [a.GetPDBResidueInfo() for a in (bond.GetBeginAtom(), bond.GetEndAtom())]
        if left.GetResidueNumber() == right.GetResidueNumber():
            key = (left.GetResidueName(), frozenset([left.GetName().strip(), right.GetName().strip()]))
            standard[key] = int(bond.GetBondTypeAsDouble())
    for a, b in app.PDBFile(str(pdb)).topology.bonds():
        i, j = int(a.id), int(b.id)
        if i not in indices or j not in indices or orders[i, j] or orders[j, i]:
            continue
        if a.residue is b.residue:
            key = (a.residue.name, frozenset([a.name, b.name]))
            # OpenMM uses CD1 for ILE where the RDKit template uses CD. Its
            # connectivity is unambiguous. Only the multiple bonds need orders.
            orders[i, j] = standard.get(key, 1)
        elif {a.name, b.name} == {"C", "N"}:
            orders[i, j] = 1


def chain_molecule(pdb: Path, chain: str) -> Ligand:
    """Read a PDB chain. No distance-based perception, capping or added atoms.

    A repeated target on a CONECT row encodes bond order in the public ABFEP inputs. Use the
    supplied formal charges, including zero, rather than a PDB reader's inferred zwitterions.
    """
    from openff.toolkit import Molecule
    from rdkit import Chem

    if len(chain) != 1 or not chain.strip():
        raise ProteinError("forcefield.cofactor_chains needs single nonblank PDB chain IDs")
    lines = pdb.read_text().splitlines()
    # Ross reuses the peptide chain letter on two crystallographic waters after TER.
    atoms = [ln for ln in lines if ln.startswith(("ATOM  ", "HETATM")) and ln[21] == chain
             and ln[17:20].strip() not in WATER]
    name = f"{pdb.name} chain {chain}"
    if not atoms or any(ln[16] != " " for ln in atoms) or sum(ln.startswith("MODEL ") for ln in lines) > 1:
        raise ProteinError(f"{name}: need one model with every cofactor atom in a single location")
    mol = Chem.RWMol()
    coords = Chem.Conformer(len(atoms))
    indices = {}
    for ln in atoms:
        serial, symbol, charge = int(ln[6:11]), ln[76:78].strip().capitalize(), ln[78:80].strip()
        if serial in indices or not symbol or (charge and (len(charge) != 2 or charge[1] not in "+-")):
            raise ProteinError(f"{name}: need unique atom serials, element symbols and PDB formal charges")
        atom = Chem.Atom(symbol)
        if charge:
            atom.SetFormalCharge(int(charge[1] + charge[0]))
        i = indices[serial] = mol.AddAtom(atom)
        coords.SetAtomPosition(i, tuple(float(ln[k:k+8]) for k in (30, 38, 46)))
    mol.AddConformer(coords)
    orders = Counter()
    for ln in lines:
        if ((ln.startswith("LINK  ") and chain in (ln[21], ln[51]))
                or (ln.startswith("SSBOND") and chain in (ln[15], ln[29]))):
            raise ProteinError(f"{name}: LINK and SSBOND are unsupported for a cofactor chain")
        if ln.startswith("CONECT"):
            first = int(ln[6:11])
            for k in range(11, len(ln.rstrip()), 5):
                second = int(ln[k:k+5])
                if (first in indices) != (second in indices):
                    raise ProteinError(f"{name}: a cofactor cannot be bonded to another chain")
                if first in indices:
                    orders[first, second] += 1
    _standard_bonds(pdb, indices, orders)
    for (a, b), order in orders.items():
        if order > 3 or (orders[b, a] and orders[b, a] != order) or a == b:
            raise ProteinError(f"{name}: unsupported or ambiguous CONECT bond {a}-{b}")
        if a < b or not orders[b, a]:
            mol.AddBond(indices[a], indices[b], (Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
                                                 Chem.BondType.TRIPLE)[order-1])
    Chem.SanitizeMol(mol)
    if (len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumImplicitHs() or a.GetNumRadicalElectrons()
                                               for a in mol.GetAtoms())):
        raise ProteinError(f"{name}: need all CONECT bonds and orders, formal charges and explicit hydrogens")
    Chem.AssignStereochemistryFrom3D(mol)
    offmol = Molecule.from_rdkit(mol, allow_undefined_stereo=False, hydrogens_are_explicit=True)
    offmol.name = name
    return Ligand(name=name, offmol=offmol, source=str(pdb))


def check_unique_templates(molecules, forcefield) -> None:
    """OpenMM matches by bonded graph and element alone, regardless of charge, bond order or stereo."""
    import networkx as nx

    known = []
    for molecule in molecules:
        mol = molecule.offmol
        graph = nx.Graph()
        graph.add_nodes_from((i, {"z": a.atomic_number}) for i, a in enumerate(mol.atoms))
        graph.add_edges_from((b.atom1_index, b.atom2_index) for b in mol.bonds)
        if not nx.is_connected(graph):
            raise ProteinError(f"{molecule.name}: each ligand and cofactor must be one connected molecule")
        for other, name in known:
            if nx.is_isomorphic(graph, other, node_match=lambda a, b: a["z"] == b["z"]):
                raise ProteinError(f"{molecule.name} and {name} have the same OpenMM template graph")
        top, _ = molecule.to_openmm()
        if top.getNumResidues() != 1 or len(forcefield.getUnmatchedResidues(top)) != 1:
            raise ProteinError(f"{molecule.name}: need a single residue distinct from existing force-field templates")
        known.append((graph, molecule.name))


def add_cofactors(protein, molecules, cfg, forcefield):
    """Register the receptor molecules independently of the alchemical ligand."""
    from cufep.workflow import _remove_clashing_waters

    if not molecules:
        return
    if len(molecules) > 99:
        raise ProteinError("too many cofactors for three-character residue names")
    # Graph checks below see each molecule under its temporary LIG name. A named XML
    # matcher could otherwise replace its assigned charges after the final rename.
    names = [f"X{i:02d}" for i in range(1, len(molecules) + 1)]
    for name in names:
        if name in forcefield._templates:
            raise ProteinError(f"generated cofactor name {name} conflicts with a force-field residue template")
    check_unique_templates(molecules, forcefield)
    method = cfg.forcefield.cofactor_charges or cfg.forcefield.ligand_charges
    modeller = app.Modeller(protein.topology, protein.positions)
    for name, molecule in zip(names, molecules, strict=True):
        assign_partial_charges(molecule, method)
        top, pos = molecule.to_openmm()
        residue = next(top.residues())
        residue.name = name
        residue.chain.id = next((x for x in "ZYXWVUTSRQPONMLKJIHGFEDCBAzyxwvutsrqponmlkjihgfedcba0123456789"
                                 if x not in {c.id for c in modeller.topology.chains()}), None)
        if residue.chain.id is None:
            raise ProteinError("too many chains for PDB chain identifiers")
        if not np.isfinite(molecule.positions_nm()).all():
            raise ProteinError(f"{molecule.name}: nonfinite cofactor coordinates")
        n = _remove_clashing_waters(modeller, molecule.positions_nm()[molecule.heavy_atom_indices()])
        modeller.add(top, pos)
        protein.report.notes.append(
            f"{residue.name}: {molecule.name} as one noncovalent cofactor, {molecule.n_atoms} atoms, "
            f"charge {molecule.formal_charge:+d}, {cfg.forcefield.ligand}, {method}, "
            f"{n} overlapping water(s) removed")
    protein.topology, protein.positions = modeller.topology, modeller.positions
    protein.cofactors = tuple(molecules)
