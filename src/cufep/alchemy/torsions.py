"""The rotatable axes of a ligand: the bonds whose proper torsions a path can soften.

The rule is the one issue #34 gives as that of Wu, König, Boresch and Cossins (J. Chem. Theory
Comput. 2025, 21, 8330); the main text of the paper was not at hand when this was written, so the
two patterns are the issue's and are not checked against the paper. On the graph of the heavy
atoms of the ligand:

- a candidate is the bond between the second and the third atom of a match of ``ROTOR``: a single
  bond outside every ring between two atoms that are neither in a triple bond nor terminal;
- the N-C bond of a match of ``AMIDE`` is taken out;
- a bond is counted once, whichever way and however often the patterns match it.

The axes are chosen once on the prepared ligand and are the same in both legs; they are given in
the atom numbers of the molecule that was passed in (hydrogens included), so that each leg can
map them to the atoms of its System.
"""
from __future__ import annotations

#: a rotatable bond: the two atoms in the middle, each neither in a triple bond nor terminal, joined
#: by a single bond that is in no ring
ROTOR = "[!#1]~[!$(*#*)&!D1]-!@[!$(*#*)&!D1]~[!#1]"
#: an amide: its N-C bond is no axis
AMIDE = "[NX3][CX3](=[OX1])[#6]"
#: more matches than any ligand has; RDKit stops at 1000 unless it is told otherwise
_ALL_MATCHES = 10_000_000
_INDEX = "_cufep_atom_index"


def without_hydrogens(mol):
    """``mol`` as the patterns are matched on it, and where its atoms are in ``mol``: ``(the molecule after
    RDKit's RemoveHs, for every atom of that molecule its index in mol)``. One function for the choice of the
    axes and for the record of the atoms a leg writes (``path.json``)."""
    from rdkit import Chem

    tagged = Chem.Mol(mol)
    for atom in tagged.GetAtoms():
        atom.SetIntProp(_INDEX, atom.GetIdx())
    heavy = Chem.RemoveHs(tagged)
    return heavy, [atom.GetIntProp(_INDEX) for atom in heavy.GetAtoms()]


def rotatable_axes(mol) -> tuple[tuple[int, int], ...]:
    """The rotatable axes of ``mol`` (an RDKit molecule, with or without explicit hydrogens): pairs of
    its atom indices, the lower one first, in ascending order."""
    from rdkit import Chem

    heavy, index = without_hydrogens(mol)

    def bonds(pattern: str, first: int) -> set[tuple[int, int]]:
        query = Chem.MolFromSmarts(pattern)
        matches = heavy.GetSubstructMatches(query, uniquify=False, maxMatches=_ALL_MATCHES)
        return {(min(m[first], m[first + 1]), max(m[first], m[first + 1])) for m in matches}

    axes = bonds(ROTOR, 1) - bonds(AMIDE, 0)
    return tuple(sorted((min(index[i], index[j]), max(index[i], index[j])) for i, j in axes))
