"""Terminal flip Monte Carlo: a terminal aromatic group of the ligand is turned by half a turn about the bond that
joins it to the rest of the ligand, and the move is accepted with the potential energy of the replica's state.

Why
    A ring whose two faces or edges differ (a substituent in one ortho or meta position, a ring atom of another
    element) has two orientations about its exocyclic bond. In a pocket the barrier between them is crossed rarely
    in the nanoseconds of a lambda window, so a calculation samples the orientation it was started in. The move
    proposes the other one directly.

The published method and what is taken from it
    Terminal flip Monte Carlo as SOMD2 implements it (OpenBioSim/somd2, ``runner/_samplers/_terminal_flip.py``,
    read 2026-11-28). SOMD2: the anchor is a non-ring atom with at least two connections, the pivot a ring atom
    bonded to it, the mobile atoms everything reached from the pivot without crossing the anchor; the angle is
    360/n degrees from the geometry of the ring (180 for a planar ring); one group is chosen uniformly and turned
    by a uniformly chosen multiple of the angle that is not a full turn; the Metropolis criterion on the total
    potential energy of the Context decides, and the positions are put back on rejection; one attempt at the start
    of each cycle of the replica exchange; the velocities are left or drawn anew.

cuFEP's rule (:func:`terminal_groups`, :func:`hybrid_flip_groups`)
    Narrower than SOMD2's, by the first scope of issue #27; every difference is cuFEP's own.

    * The axis is a bond that is in no ring; the pivot is an atom of an aromatic ring. (SOMD2 takes any ring, and
      only a non-ring anchor; here the anchor may be an atom of another ring, as in a biaryl.)
    * The group is terminal: beyond the axis lies one ring system (the pivot's, with the rings fused to it) and
      atoms in no ring. The side of the anchor must not be such a group itself (which side is the terminal one
      would not be determined). SOMD2 instead skips groups above a number of atoms, if one is given.
    * The two orientations differ: the two ring neighbours of the pivot are not equivalent atoms of the molecule
      (canonical ranks without tie breaking). A phenyl or a 2,6-dichlorophenyl ring is not turned: its half turn
      gives the configuration it had with the names of equivalent atoms exchanged.
    * In a hybrid of two ligands the anchor and the ring system of the pivot, that of each ligand, are core atoms
      (the whole ring system is in both ligands), the group is terminal in both, and the two orientations differ
      in at least one. The mobile atoms
      are those beyond the pivot in the bond graph of the hybrid: the unique atoms of both ligands turn with the
      ring. A group whose mobile atoms reach the anchor another way (a ring closed in one ligand only) or are
      held by a constraint to an atom that does not turn is left out.
    * The angle is half a turn for every group, fixed when the leg is set up: the exocyclic bond of an aromatic
      atom lies in the plane of its ring, so half a turn about it maps the plane of the ring onto itself. No
      angle is taken from the configuration.

Explicit axes (opt-in)
    Hui and de Groot, doi:10.1021/acs.jctc.6c00593, section 2.4: a terminal phenyl turns by 180 degrees,
    sp3-sp3 by ±120 and sp2(fixed)-sp3 by ±60, choosing either sign with equal probability. Eq. 15 accepts
    by the potential difference. They redraw velocities on acceptance. cuFEP instead rotates velocities with
    the moving group, including the pivot to keep the velocity constraints of bonds to its hydrogens. Each
    rotation and its inverse have equal probability. Directed axes replace automatic detection and second moves.

The default move (:class:`FlipMover`)
    One group is chosen uniformly. Its mobile atoms are turned by half a turn about the line through anchor and
    pivot (positions in the coordinates of the Context), and their velocities by the same rotation, so
    that constrained bonds inside the group keep their length and the velocities no component along them, and the
    kinetic energy is what it was. The move is its own reverse and is proposed with the same probability from
    both configurations, so it is accepted with min(1, exp(-(U' - U)/kT)), U the potential energy of the Context
    in the replica's state (lambda and REST2 as they are set): detailed balance in that state. A rejected move
    leaves positions and velocities as they were. Two evaluations of the energy per attempt.

A second move, in which the substituent opposite the pivot stays (``sampling.terminal_flip.opposite_substituent_stays``)
    cuFEP's own, not in SOMD2's implementation, and off unless it is asked for. Half a turn of the whole group carries
    a hydrogen that is off the axis to the mirrored side: the hydrogen of a hydroxyl group in the para position, whose
    oxygen lies on the axis, loses its hydrogen bond, and such a move is never accepted (found on the A2A edges with a
    4-hydroxyphenyl or a 3-chloro-4-hydroxyphenyl ring: 0 to 2 of 3880 moves in the complex leg). Where the pivot is
    in one ring, a ring of six atoms, and the ring atom opposite it (Y) carries one atom outside the ring (X) with
    atoms beyond it, the group gets a second move: after the half turn of the group, the atoms beyond X are turned by
    half a turn about the line through Y and X as they then lie. Both turns are rigid, so bond lengths, the angles at
    X and constrained bonds are kept; the bond Y-X lies near the axis of the first turn, so the atoms beyond X end
    close to where they were while the ring has turned under them. The velocities of X and of the atoms beyond it
    are turned by both rotations (X keeps its place on the second axis), so that the kinetic energy is what it was
    and a constrained bond from X has no velocity along it. Done twice the move gives the configuration and the
    velocities it started from (the second axis is the first one turned), so it is proposed with the same
    probability from both and accepted by the same criterion. The two moves of a group are two entries of the list
    one is chosen from. Left out: a substituent held by a constraint to the ring.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cufep.sampling.relocation_mc import KB_KJ_PER_MOL_K

#: what the conditions of the samples say of the rule and of the move, changed with either: a leg that makes the
#: moves does not go on from samples made under another text. The move is outside the System, so nothing else
#: tells its samples apart (third review of PR #28: the turn by nearest images was corrected under the text it had,
#: "... half a turn, velocities turned with it", and a leg that had accepted such a turn could be continued and
#: analysed with samples of the corrected move)
FLIP_RULE = ("aromatic terminal groups whose two orientations differ; half a turn in the coordinates of the Context, "
             "velocities turned with it")
#: the same with the second move of a group whose ring atom opposite the pivot carries a substituent
FLIP_RULE_STAYS = FLIP_RULE + "; and the same with the substituent opposite the pivot turned back about its bond"
EXPLICIT_FLIP_RULE = ("directed ligand axes, 180 or equiprobable signed 60/120 degrees in the coordinates of the "
                      "Context, velocities including the pivot turned with the group")


@dataclass(frozen=True)
class FlipGroup:
    """A terminal group: the atoms of the axis (they do not move) and the atoms that turn about it."""

    anchor: int
    pivot: int
    mobile: tuple[int, ...]
    #: the second move of a group: after the half turn of the mobile atoms, ``second`` (X and the atoms beyond it) are
    #: turned by half a turn about the line through ``second_axis`` (Y, the ring atom opposite the pivot, and X, the
    #: atom it carries; X, on the line, keeps its place and has its velocity turned); empty for the move in which
    #: the whole group turns
    second_axis: tuple[int, ...] = ()
    second: tuple[int, ...] = ()
    #: explicit axes include the pivot in mobile (its velocity rotates, its position stays)
    explicit_degrees: int | None = None

    def to_dict(self) -> dict:
        out = {"anchor": int(self.anchor), "pivot": int(self.pivot), "mobile": [int(i) for i in self.mobile]}
        if self.second:
            out.update(second_axis=[int(i) for i in self.second_axis], second=[int(i) for i in self.second])
        if self.explicit_degrees is not None:
            out["degrees"] = self.explicit_degrees
        return out


@dataclass
class FlipSpec:
    """What a mover needs: the groups (atom indices of the System), the temperature and the interval."""

    groups: list[FlipGroup]
    temperature_K: float
    interval_ps: float
    #: per group, where it was found (names of the ligands' atoms), for the log and the result
    names: list[str] = field(default_factory=list)

    def record(self) -> dict:
        """What the conditions of the samples say of the moves."""
        return {"rule": rule_of(self.groups), "interval_ps": float(self.interval_ps),
                "groups": [g.to_dict() for g in self.groups]}


def rule_of(groups) -> str:
    """The rule as the conditions of the samples name it, for these groups."""
    if any(g.explicit_degrees is not None for g in groups):
        return EXPLICIT_FLIP_RULE
    return FLIP_RULE_STAYS if any(g.second for g in groups) else FLIP_RULE


# ------------------------------------------------------------------------------------------- the rule
def _beyond(neighbours: dict[int, set[int]], pivot: int, anchor: int) -> set[int] | None:
    """The atoms reached from ``pivot`` without using the bond pivot-anchor, the pivot left out; None if the
    anchor is reached another way (the bond is in a ring)."""
    seen, stack = {pivot}, [pivot]
    while stack:
        i = stack.pop()
        for j in neighbours[i]:
            if i == pivot and j == anchor:
                continue
            if j == anchor:
                return None
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return seen - {pivot}


def _ring_systems(mol) -> dict[int, int]:
    """Atom -> number of its ring system (rings that share an atom are one system); atoms in no ring are absent."""
    system: dict[int, int] = {}
    groups: list[set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        ring = set(ring)
        touching = [g for g in groups if g & ring]
        for g in touching:
            ring |= g
            groups.remove(g)
        groups.append(ring)
    for k, g in enumerate(groups):
        for i in g:
            system[i] = k
    return system


def terminal_groups(mol) -> list[dict]:
    """The terminal aromatic groups of a molecule (an RDKit molecule with its hydrogens), by the rule of the
    module: for each ``anchor``, ``pivot``, ``mobile`` (sorted atom indices), ``ring`` (the atoms of the pivot's
    ring system), ``distinct`` (whether the two orientations differ) and ``opposite`` (for the second move: Y, X
    and the sorted atoms beyond X, or None: the pivot is in one ring, of six atoms, the ring atom opposite it
    carries one atom outside the ring system, and that atom has atoms beyond it)."""
    from rdkit import Chem

    neighbours = {a.GetIdx(): {n.GetIdx() for n in a.GetNeighbors()} for a in mol.GetAtoms()}
    systems = _ring_systems(mol)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    rings = [list(ring) for ring in mol.GetRingInfo().AtomRings()]

    def opposite(pivot: int):
        mine = [ring for ring in rings if pivot in ring]
        if len(mine) != 1 or len(mine[0]) != 6:
            return None
        y = mine[0][(mine[0].index(pivot) + 3) % 6]
        outside = [j for j in neighbours[y] if j not in systems]
        if len(outside) != 1 or len(neighbours[y]) != 3:
            return None
        beyond = _beyond(neighbours, outside[0], y)
        return (y, outside[0], sorted(beyond)) if beyond else None

    def side(pivot: int, anchor: int) -> set[int] | None:
        """The atoms beyond the axis if they are a terminal group with an aromatic pivot, else None."""
        if not mol.GetAtomWithIdx(pivot).GetIsAromatic() or pivot not in systems:
            return None
        mobile = _beyond(neighbours, pivot, anchor)
        if mobile is None or {systems[i] for i in mobile | {pivot} if i in systems} != {systems[pivot]}:
            return None
        return mobile

    found = []
    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for pivot, anchor in ((i, j), (j, i)):
            mobile = side(pivot, anchor)
            if mobile is None:
                continue
            # the terminal side of the bond is the smaller one (heavy atoms); with as many on both sides it is
            # not determined, and neither is turned
            beyond = len((mobile | {pivot}) & heavy)
            if not beyond < len(heavy) - beyond:
                continue
            ring = {k for k, s in systems.items() if s == systems[pivot]}
            beside = sorted(neighbours[pivot] & ring)
            distinct = len(beside) != 2 or ranks[beside[0]] != ranks[beside[1]]
            found.append({"anchor": anchor, "pivot": pivot, "mobile": sorted(mobile), "ring": sorted(ring),
                          "distinct": bool(distinct), "opposite": opposite(pivot)})
    return sorted(found, key=lambda g: (g["anchor"], g["pivot"]))


def ligand_graph(mol_a, mol_b, mapping: dict[int, int]) -> tuple[dict[int, int], dict[int, int], set, set]:
    """The two ligands as one graph without a System: the atoms of A as they are numbered, the unique atoms of B
    after them. Returns ``(atom of A -> atom of the graph, atom of B -> atom of the graph, bonded pairs, pairs
    with a hydrogen)``; the last are the pairs a System with constrained bonds to hydrogen holds."""
    n_a = mol_a.GetNumAtoms()
    b_to_a = {j: i for i, j in mapping.items()}
    unique_b = [j for j in range(mol_b.GetNumAtoms()) if j not in b_to_a]
    to_a = {i: i for i in range(n_a)}
    to_b = {**b_to_a, **{j: n_a + k for k, j in enumerate(unique_b)}}
    bonds, with_hydrogen = set(), set()
    for mol, to in ((mol_a, to_a), (mol_b, to_b)):
        for bond in mol.GetBonds():
            i, j = to[bond.GetBeginAtomIdx()], to[bond.GetEndAtomIdx()]
            pair = (min(i, j), max(i, j))
            bonds.add(pair)
            if 1 in (bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()):
                with_hydrogen.add(pair)
    return to_a, to_b, bonds, with_hydrogen


def mapped_flip_groups(mol_a, mol_b, mapping, opposite_substituent_stays=False, axes=()):
    """Resolve the directed axes on the same ligand graph for planning and restart checks."""
    return hybrid_flip_groups(mol_a, mol_b, mapping, *ligand_graph(mol_a, mol_b, mapping),
                              opposite_substituent_stays=opposite_substituent_stays, axes=axes)


def suggested_axes(mol_a, mol_b, mapping):
    """Suggest one direction per eligible nonaromatic bond, without changing sampling.

    Prefer the smaller side, with at least one heavy atom beyond the pivot.
    Keep SDF indices for YAML and use hybrid indices only to remove duplicates.
    """
    graph = ligand_graph(mol_a, mol_b, mapping)
    candidates = {}
    for endpoint, mol, to in zip(("A", "B"), (mol_a, mol_b), graph[:2], strict=True):
        heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
        neighbours = {i: {a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()} & heavy for i in heavy}
        for anchor in sorted(heavy):
            for pivot in sorted(neighbours[anchor]):
                branch = _beyond(neighbours, pivot, anchor)
                if not branch or len(neighbours[anchor]) < 2:
                    continue
                axis = (endpoint, anchor, pivot)
                try:
                    groups, _ = hybrid_flip_groups(mol_a, mol_b, mapping, *graph, axes=[axis])
                except ValueError:
                    continue  # Ring bonds, changed angle classes and constraint crossings cannot be proposed.
                degrees = groups[0].explicit_degrees
                if degrees not in (60, 120):
                    continue
                key = frozenset((to[anchor], to[pivot]))
                option = (len(groups[0].mobile), axis, degrees)
                candidates[key] = min(option, candidates.get(key, option))
    return sorted((axis, angle) for _, axis, angle in candidates.values())


def _axis_degrees(mol, anchor: int, pivot: int) -> int:
    """The turn on one endpoint, for an oriented single bond outside rings."""
    from rdkit import Chem

    bond = mol.GetBondBetweenAtoms(anchor, pivot)
    if bond is None or bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
        raise ValueError(f"terminal_flip axis {anchor}->{pivot} must be a single bond outside rings")
    a, p = mol.GetAtomWithIdx(anchor), mol.GetAtomWithIdx(pivot)
    if a.GetAtomicNum() > 1 and p.GetIsAromatic():
        return 180
    if p.GetHybridization() == Chem.HybridizationType.SP3:
        if a.GetHybridization() == Chem.HybridizationType.SP3:
            return 120
        if a.GetHybridization() == Chem.HybridizationType.SP2:
            return 60
    raise ValueError(f"unsupported terminal_flip axis {anchor}->{pivot}: expected aromatic pivot, sp3-sp3 or sp2-sp3")


def _explicit_groups(axes, mol_a, mol_b, mapping, to_hybrid_a, to_hybrid_b, neighbours, constraints):
    """A selected branch can be unique to one end, for example a separately mapped terminal ring."""
    groups, record = [], []
    seen = set()
    core = {to_hybrid_a[i] for i in mapping}
    inverse = {j: i for i, j in mapping.items()}
    for endpoint, anchor, pivot in axes:
        if endpoint == "A":
            mol, to, other, match = mol_a, to_hybrid_a, mol_b, mapping
        else:
            mol, to, other, match = mol_b, to_hybrid_b, mol_a, inverse
        if anchor not in to or pivot not in to:
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} outside ligand {endpoint}")
        degrees = _axis_degrees(mol, anchor, pivot)
        shared = anchor in match and pivot in match
        if shared and degrees != _axis_degrees(other, match[anchor], match[pivot]):
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} changes angle class between endpoints")
        a, p = int(to[anchor]), int(to[pivot])
        key = frozenset((a, p))
        if key in seen:
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} repeats a hybrid bond")
        seen.add(key)
        mobile = _beyond(neighbours, p, a)
        if not mobile or a not in neighbours[p]:
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} must separate a moving group in the hybrid")
        # C-H constraints at an sp3 pivot require its velocity to turn with the hydrogens.
        mobile.add(p)
        if not shared and mobile & core:
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} would rotate the core around a unique bond")
        if any((i in mobile) != (j in mobile) for i, j in constraints):
            raise ValueError(f"terminal_flip axis {anchor}->{pivot} would cross a constraint")
        groups.append(FlipGroup(a, p, tuple(sorted(mobile)), explicit_degrees=degrees))
        record.append({"found_in": endpoint, "anchor": anchor, "pivot": pivot, "hybrid_axis": [a, p],
                       "degrees": degrees, "used": True, "why_not": None, "mobile_atoms": len(mobile)})
    return groups, record


def hybrid_flip_groups(mol_a, mol_b, mapping: dict[int, int], to_hybrid_a: dict[int, int],
                       to_hybrid_b: dict[int, int], bonds, constraints=(),
                       opposite_substituent_stays: bool = False, axes=()) -> tuple[list[FlipGroup], list[dict]]:
    """The groups of a hybrid of ligands A and B that the moves turn, and a record of every terminal group of
    either ligand with what was decided of it (``used``, or ``why_not``).

    ``mol_a``, ``mol_b``: the ligands (RDKit molecules with hydrogens); ``mapping``: atom of A -> atom of B (the
    core); ``to_hybrid_*``: atom of the ligand -> atom of the hybrid System; ``bonds``: the bonded pairs of the
    hybrid System (both ligands); ``constraints``: its constrained pairs. With ``opposite_substituent_stays`` a
    group whose ring atom opposite the pivot carries a substituent with atoms beyond its first atom, in either
    ligand, is followed by its second move (the module's docstring): the atom X is one atom of the hybrid, the
    atoms beyond it are those of the hybrid (the unique atoms of both ligands), and no constraint joins one of
    them to an atom other than X that is not one of them. The record of the group says whether it has the move.
    """
    neighbours: dict[int, set[int]] = {}
    for i, j in bonds:
        neighbours.setdefault(int(i), set()).add(int(j))
        neighbours.setdefault(int(j), set()).add(int(i))
    if axes and axes != "auto":
        return _explicit_groups(axes, mol_a, mol_b, mapping, to_hybrid_a, to_hybrid_b, neighbours, constraints)
    core_a, core_b = set(mapping), set(mapping.values())
    b_to_a = {j: i for i, j in mapping.items()}
    of_a = {(g["anchor"], g["pivot"]): g for g in terminal_groups(mol_a)}
    of_b = {(g["anchor"], g["pivot"]): g for g in terminal_groups(mol_b)}
    groups, record, seen = [], [], set()

    def note(ligand: str, g: dict, hybrid_axis, why_not: str | None, mobile=()) -> None:
        record.append({"found_in": ligand, "anchor": g["anchor"], "pivot": g["pivot"],
                       "mobile_atoms_of_the_ligand": len(g["mobile"]), "distinct": g["distinct"],
                       "hybrid_axis": None if hybrid_axis is None else [int(hybrid_axis[0]), int(hybrid_axis[1])],
                       "used": why_not is None, "why_not": why_not, "mobile_atoms": len(mobile)})

    for ligand, mine, other, core, other_core, to_hybrid, to_other, other_to_hybrid in (
            ("A", of_a, of_b, core_a, core_b, to_hybrid_a, mapping, to_hybrid_b),
            ("B", of_b, of_a, core_b, core_a, to_hybrid_b, b_to_a, to_hybrid_a)):
        for (anchor, pivot), g in mine.items():
            # one decision and one record per bond of the hybrid, whichever ligand it is found in first
            axis = (to_hybrid[anchor], to_hybrid[pivot])
            if axis in seen:
                continue
            seen.add(axis)
            if anchor not in core or not set(g["ring"]) <= core:
                note(ligand, g, axis, "the ring or the anchor is in one ligand only")
                continue
            twin = other.get((to_other[anchor], to_other[pivot]))
            if twin is None:
                note(ligand, g, axis, "not a terminal group of the other ligand")
                continue
            # the ring system of the other ligand too (review of 3367749: a naphthyl of A on the ring of a phenyl
            # of B was taken from B, and the whole naphthyl turned)
            if not set(twin["ring"]) <= other_core:
                note(ligand, g, axis, "the ring or the anchor is in one ligand only")
                continue
            if not (g["distinct"] or twin["distinct"]):
                note(ligand, g, axis, "the two orientations do not differ in either ligand")
                continue
            mobile = _beyond(neighbours, axis[1], axis[0])
            if mobile is None:
                note(ligand, g, axis, "the atoms beyond the pivot reach the anchor in the hybrid")
                continue
            held = [pair for pair in constraints if (int(pair[0]) in mobile) != (int(pair[1]) in mobile)]
            if held:
                note(ligand, g, axis, "a constraint joins an atom that turns to one that does not", mobile)
                continue
            groups.append(FlipGroup(anchor=int(axis[0]), pivot=int(axis[1]), mobile=tuple(sorted(mobile))))
            note(ligand, g, axis, None, mobile)
            if not opposite_substituent_stays:
                continue
            # the second move: the substituent opposite the pivot, as either ligand has it, in atoms of the hybrid
            found = {(to[o[0]], to[o[1]]) for o, to in ((g["opposite"], to_hybrid), (twin["opposite"], other_to_hybrid))
                     if o is not None}
            why_not, second = None, set()
            if not found:
                why_not = "no substituent with atoms beyond its first opposite the pivot"
            elif len(found) > 1:
                why_not = "the substituent opposite the pivot is another atom in each ligand"
            else:
                (y, x), = found
                second = _beyond(neighbours, x, y)
                if not second:
                    why_not = "the atoms beyond the substituent reach the ring in the hybrid"
                else:
                    # X with the atoms beyond it: its place is on the second axis and stays, its velocity is turned
                    # with theirs, so that a constrained bond from X to one of them keeps no velocity along it
                    second = second | {x}
                    if any((int(i) in second) != (int(j) in second) for i, j in constraints):
                        why_not = "a constraint joins the substituent to an atom of the ring"
            record[-1]["opposite_substituent_stays"] = why_not is None
            if why_not is not None:
                record[-1]["why_no_second_move"] = why_not
                continue
            groups.append(FlipGroup(anchor=int(axis[0]), pivot=int(axis[1]), mobile=tuple(sorted(mobile)),
                                    second_axis=(int(y), int(x)), second=tuple(sorted(int(i) for i in second))))
    if axes == "auto":
        # Retain both aromatic moves. The other end of an aromatic axis can also
        # be an sp3 pivot, so de-duplicate by the undirected hybrid bond.
        taken = {frozenset((g.anchor, g.pivot)) for g in groups}
        extra = []
        for (side, anchor, pivot), _ in suggested_axes(mol_a, mol_b, mapping):
            to = to_hybrid_a if side == "A" else to_hybrid_b
            if frozenset((to[anchor], to[pivot])) not in taken:
                extra.append((side, anchor, pivot))
        added, decisions = _explicit_groups(extra, mol_a, mol_b, mapping, to_hybrid_a, to_hybrid_b,
                                             neighbours, constraints)
        groups.extend(added)
        record.extend(decisions)
    return groups, record


# ------------------------------------------------------------------------------------------- the move
def half_turn(positions: np.ndarray, box: np.ndarray, group: FlipGroup) -> tuple[np.ndarray, np.ndarray]:
    """``positions`` (nm) with the mobile atoms of ``group`` turned by half a turn about the line through its anchor
    and its pivot, and the matrix they were turned with.

    The atoms are turned where they are in ``positions``, the coordinates of the Context, and no atom is moved to a
    periodic image (``box`` is not used). OpenMM computes the constraints and the bonded terms of a molecule from
    the differences of these coordinates as they are, so a molecule is whole in them wherever it lies in the cell,
    also across its edge; the turn is rigid in them, keeps every distance within the group and to the axis, and
    made twice gives the configuration it started from. (Until the second review of PR #28 every atom was taken
    by its nearest image to the pivot. In a cell of 3 nm, with the pivot at the origin and the axis along x, the
    hydrogen of a constrained C-H at x = 1.45 and 1.55 nm was put at x = -1.45: the distance OpenMM constrains
    went from 0.10 to 2.90 nm, the energy did not change, and the move was accepted. An atom more than half a cell
    from the pivot was also not turned back, the finding of the review before.)"""
    x = np.array(positions, dtype=float)
    pivot = x[group.pivot]
    axis = pivot - x[group.anchor]
    axis = axis / np.linalg.norm(axis)
    rotation = 2.0 * np.outer(axis, axis) - np.eye(3)              # half a turn about ``axis``
    mobile = np.asarray(group.mobile, dtype=np.int64)
    x[mobile] = pivot + (x[mobile] - pivot) @ rotation.T
    return x, rotation


def second_turn(positions: np.ndarray, box: np.ndarray, group: FlipGroup) -> tuple[np.ndarray, np.ndarray]:
    """``positions`` (nm) with the atoms ``group.second`` turned by half a turn about the line through the two atoms
    of ``group.second_axis`` as they lie in ``positions`` (after :func:`half_turn`), and the matrix they were
    turned with; in the coordinates as they are, like :func:`half_turn`."""
    x = np.array(positions, dtype=float)
    origin = x[group.second_axis[1]]
    axis = origin - x[group.second_axis[0]]
    axis = axis / np.linalg.norm(axis)
    rotation = 2.0 * np.outer(axis, axis) - np.eye(3)
    atoms = np.asarray(group.second, dtype=np.int64)
    x[atoms] = origin + (x[atoms] - origin) @ rotation.T
    return x, rotation


def proposed(positions: np.ndarray, box: np.ndarray, group: FlipGroup, *, sign: int = 1) -> tuple:
    """Return the new positions and the one or two rotations. For ±60/120 the inverse has opposite sign."""
    if group.explicit_degrees in (60, 120):
        x = np.array(positions, dtype=float)
        pivot = x[group.pivot]
        axis = pivot - x[group.anchor]
        axis /= np.linalg.norm(axis)
        angle = np.deg2rad(sign * group.explicit_degrees)
        # Rodrigues' formula. cross(axis, I).T maps a column vector v to axis cross v.
        c = np.cos(angle)
        rotation = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + np.sin(angle) * np.cross(axis, np.eye(3)).T
        mobile = np.asarray(group.mobile, dtype=np.int64)
        x[mobile] = pivot + (x[mobile] - pivot) @ rotation.T
        return x, rotation, None
    y, rotation = half_turn(positions, box, group)
    if not group.second:
        return y, rotation, None
    y, rotation_back = second_turn(y, box, group)
    return y, rotation, rotation_back


class FlipMover:
    """Attempts terminal flips in one OpenMM Context (the module's docstring)."""

    def __init__(self, spec: FlipSpec, context, seed: int) -> None:
        if not spec.groups:
            raise ValueError("no terminal group to turn")
        self.spec = spec
        self.context = context
        self.rng = np.random.default_rng(int(seed))
        self.beta = 1.0 / (KB_KJ_PER_MOL_K * float(spec.temperature_K))

    def _potential(self) -> float:
        import openmm.unit as u

        return float(self.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))

    def attempt(self, state=None) -> dict:
        """One move on the configuration of the Context, in the state the Context is set to. Returns ``group``
        (its number), ``accepted`` and ``log_r`` (-(U' - U)/kT). The Context is changed only by a move that is
        accepted."""
        import openmm.unit as u

        st = self.context.getState(getPositions=True, getVelocities=True)
        x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer), dtype=float)
        v = np.asarray(st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond), dtype=float)
        box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer), dtype=float)
        k = int(self.rng.integers(len(self.spec.groups)))
        group = self.spec.groups[k]
        signed = group.explicit_degrees in (60, 120)
        sign = -1 if signed and self.rng.integers(2) else 1
        y, rotation, rotation_back = proposed(x, box, group, sign=sign)
        u_x = self._potential()
        self.context.setPositions(y)
        log_r = -self.beta * (self._potential() - u_x)
        result = {"group": k, "accepted": False, "log_r": float(log_r)}
        if not np.isfinite(log_r) or np.log(self.rng.random()) >= log_r:
            self.context.setPositions(x)
            return result
        mobile = np.asarray(group.mobile, dtype=np.int64)
        v[mobile] = v[mobile] @ rotation.T
        if group.second:
            second = np.asarray(group.second, dtype=np.int64)
            v[second] = v[second] @ rotation_back.T
        self.context.setVelocities(v)
        result["accepted"] = True
        return result
