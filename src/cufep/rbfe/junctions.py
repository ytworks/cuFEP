"""The junctions of a hybrid topology: where atoms that are dummies at an end are bonded to atoms of both ligands,
and which bonded terms between the dummies and the physical atoms the dummies keep at that end.

Why
    At an end of a relative transformation the atoms unique to the other ligand are dummies: their nonbonded
    interactions are off, their bonded terms are not. The free energy is that of the physical ligand only if the
    dummies contribute a constant to the partition function, whatever the configuration of the physical atoms. With
    every bonded term kept, redundant terms between dummies and physical atoms make that contribution depend on
    physical coordinates (two dihedral terms from one dummy to two physical atoms depend on the angle between
    those two; two angle terms from one dummy to two physical atoms depend on the angle between them), and the end
    is then not the physical ligand.

The published rule
    Fleck, Wieder and Boresch, J. Chem. Theory Comput. 2021, 17, 4403 ("Dummy Atoms in Alchemical Free Energy
    Calculations"), sections 2 and 3.3. Its condition: "a dummy atom is attached to physical atoms by three
    nonredundant bonded energy terms"; terms beyond these that join dummies and physical atoms are redundant.
    The physical bridge atom X is the physical atom bonded to dummies, the dummy bridge atom D a dummy bonded to
    X; the junction is named by the number of physical groups bound to X.

    * Terminal junction (one physical group R on X): "one can always keep all bond angle terms"; of the dihedrals,
      "one has to identify the physical atoms two bonds away from the physical bridge atom. For one of them, all
      dihedral angles reaching into the dummy group(s) can be kept. Any dihedral angle terms that originate from
      the respective other physical atoms and reach into the dummy group(s) have to be deleted." No term is
      modified.
    * Dual junction (two): two ways. "The first option is to use a consecutive bond, angle, and dihedral angle
      term [...]. To prevent flapping, the periodicity of the dihedral angle term has to be removed", in its
      calculation (TOL2PYR-2) "the force constant of the dihedral angle was increased to 100 kcal/mol, its
      periodicity changed to 1", the other angle of the dummy bridge atom deleted. "Alternatively, one can anchor
      the dummy bridge atom DC by one bond and two bond angles", these set to 90 degrees and 100 kcal/mol/rad^2 and
      "all dihedral angle terms starting from DC into the physical system" deleted. Of the dihedrals of the dummies
      behind D, "all dihedral angle terms must either terminate at atom C1 or C5; the respective other dihedrals
      need to be deleted". Two groups of dummies on one bridge: "any dihedral angle terms involving dummy atoms of
      both groups still need to be deleted", while with a bond, an angle and a dihedral for each "one can safely
      include the angle bending term involving the physical and the two dummy bridge atoms".
    * Triple junction (three): planar, the terms to one physical neighbour deleted and two angles of 90 degrees;
      not planar, "this clean separability is not possible" with angles alone, and weak angles (3.55
      kcal/mol/rad^2 in its calculations) lessen the dependence.

What was measured here (``spikes/out/m45``, 2026-11-29; the reason for the choice below)
    The contribution of a dummy at a dual junction by quadrature over its directions, for physical angles of 100
    to 140 degrees between the two core atoms: with every term kept it changes by 5.5 kT; with the two angles of
    90 degrees it follows -ln(sin angle) to four digits (0.43 kT over that range), the Jacobian of two angles to
    two directions, so that way lessens the dependence and does not remove it. A bond, an angle and a dihedral
    give a constant.

What a junction is in cuFEP's hybrid (cuFEP's reading of the rule for this topology)
    A hydrogen is never mapped onto a heavy atom, and no term of the hybrid joins atoms unique to A with atoms
    unique to B. The bonded terms of a dummy are those of its own ligand, so the physical atoms it is tied to are
    core atoms. The physical groups on the bridge that the rule counts are therefore the core atoms bonded to the
    bridge in the ligand of the dummies (a methyl carbon that becomes a nitrile carbon has four physical neighbours
    at the methyl end, and the dummy nitrogen is tied to one of them: a terminal junction).

What ``alchemy.dummy_bonded_terms: separated`` does (:func:`end_terms`)
    * Terminal junction: the paper's rule, as quoted.
    * Dual junction: the paper's first way (a bond, an angle and a dihedral without periodicity), with the dihedral
      measured from the second core atom on the bridge. Each dummy bridge atom D keeps its bond to X and its angle
      to one core atom R on X, and gets one dihedral of periodicity 1 and 100 kcal/mol (418.4 kJ/mol): that of the
      four atoms D, X, R and R', the other core atom on X (the turn of D about the line X-R, counted from R'), with
      its minimum where D is in the input structure of its ligand; its other angles to core atoms and every
      force-field dihedral and improper from D into the physical part are deleted. The dummies behind D keep
      their dihedrals that end at R; those that end at another core atom, and dihedrals with dummies of two
      groups, are deleted. The angle between two dummy bridge atoms on one bridge is kept.
      The paper's dihedral is consecutive (D-X-R-Q, Q a physical atom on R), and so was cuFEP's until 2026-11-30.
      To close it with R' is cuFEP's own, and keeps the paper's condition (the place of D is given by a distance, an
      angle and a dihedral to three physical atoms, so its contribution is a constant; the unit tests integrate
      it). Why: a dihedral to Q ties D across the bond X-R to what lies beyond it, with 100 kcal/mol and one
      minimum, at every lambda but that of the end at which D is physical; where the atoms on X turn on that bond
      (TYK2 ejm_55 -> ejm_54: the carbon that appears on a methyl carbon, which becomes the CH2 of an ethyl group
      on a nitrogen) the group that appears is held in the rotamer of the input structure in every window but the
      last. Four calculations of that edge gave ddG of -0.17 to +1.55 kcal/mol where four with every term kept
      gave +0.48 to +0.72, and the solvent leg alone -9.74 to -8.22 (plan of 2026-11-28, record of item 3). With
      R' the dummy is held to the atoms of its own bridge, where the angles of the force field hold it when it is
      physical, and turns with them.
    * A dihedral with dummies of two groups on two bridges (D1-X1-X2-D2, two bridge atoms bonded to each other) is
      deleted whatever the two junctions are: it is a term between two groups of dummies, and with it the place
      of one depends on that of the other.
    * Triple junction, planar or not: the same three terms per dummy bridge atom. The paper states its condition
      (three nonredundant terms) for every dummy and works triple junctions out with angles only; to anchor the
      dummy of a triple junction by a bond, an angle and a dihedral is cuFEP's application of that condition, and
      it gives a constant where two or three angles do not.
    A term that is deleted goes to force constant zero towards the end at which its unique atoms are dummies, and
    the added dihedral is on at that end and goes to zero towards the other; at the end at which the atoms are
    physical every term is that of the force field. Choices the paper leaves free are cuFEP's own: core atoms are
    taken in the order of their number of bonds (most first, so a heavy atom before a hydrogen and a chain before
    its end), then their number; R and R' are the first pair of core atoms on the bridge, in that order, that does
    not lie on a line with the bridge in the input structure of either ligand (the cosine of the angle R-X-R' within
    ``LINE_COS``: a dihedral about a line through its reference atom is not defined); at a terminal junction the
    dihedrals are kept through the first atom two bonds from the bridge. The line rule reads the two input
    structures only: nothing holds R' off the line X-R during a run (angles up to 154 degrees are admitted), and
    a configuration that crosses it would fail in the integration, not bias a number unseen. With REST2 the added
    dihedral is scaled as a proper torsion only where R and R' are bonded to each other (a bridge in a ring of three
    atoms), where its four atoms follow one another along bonds; the energies of the states are those of the System
    either way (review of 4eaee31).
    Junctions that are left as they are and named in the record: more than three core atoms on the bridge, dummies
    bonded to more than one core atom (a ring that closes at one end), and a bridge whose core atoms all lie on a
    line with it.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

#: the dihedral that anchors a dummy bridge atom of a dual or a triple junction: periodicity 1, 100 kcal/mol (the
#: paper's TOL2PYR-2), in kJ/mol
K_ANCHOR = 100.0 * 4.184

#: two core atoms on a bridge are taken to lie on a line with it where the cosine of the angle at the bridge is
#: beyond this (an angle above 154 degrees, or below 26): the dihedral that anchors a dummy is not measured from such
#: a pair (cuFEP's own, a rule of construction)
LINE_COS = 0.9

KINDS = {1: "terminal", 2: "dual", 3: "triple"}


@dataclass(frozen=True)
class Junction:
    """A core atom with dummies on it at one end."""

    #: the end at which the atoms are dummies: "A" (lambda 0, the atoms unique to B) or "B"
    end: str
    bridge: int
    #: the dummies bonded to the bridge
    dummies: tuple[int, ...]
    #: the core atoms bonded to the bridge in the ligand of the dummies, in the order the choices are made in
    core_neighbours: tuple[int, ...]
    kind: str
    #: whether the terms of this junction are chosen by the rule (else they are all kept)
    separated: bool
    #: the core atom through which dihedrals into the dummies are kept: at a terminal junction the atom two bonds
    #: from the bridge, at a dual or triple junction the core atom R on the bridge
    kept_through: int | None = None
    #: terminal junction: the core atoms two bonds from the bridge whose dihedrals into the dummies go to zero
    removed_through: tuple[int, ...] = ()
    #: dual or triple junction: the core atom R' on the bridge from which the added dihedrals (D, X, R, R') are
    #: counted, and their minima (degrees), one for each dummy on the bridge
    anchor: int | None = None
    anchored_at_deg: tuple[float, ...] = ()

    def to_dict(self) -> dict:
        return {"end": self.end, "bridge": int(self.bridge), "dummies": [int(i) for i in self.dummies],
                "core_neighbours": [int(i) for i in self.core_neighbours], "kind": self.kind,
                "separated": bool(self.separated),
                "kept_through": None if self.kept_through is None else int(self.kept_through),
                "removed_through": [int(i) for i in self.removed_through],
                "anchor": None if self.anchor is None else int(self.anchor),
                "anchored_at_deg": [round(float(a), 2) for a in self.anchored_at_deg]}


@dataclass
class EndTerms:
    """What the rule does to the terms of the dummies of one end."""

    junctions: list[Junction] = field(default_factory=list)
    #: positions in the torsions given that go to zero at this end
    torsions_off: list[int] = field(default_factory=list)
    #: positions in the angles given that go to zero at this end
    angles_off: list[int] = field(default_factory=list)
    #: dihedrals that are on at this end only: (atoms R', R, X, D; periodicity; phase in radians; k in kJ/mol)
    torsions_added: list[tuple] = field(default_factory=list)


def dihedral(p0, p1, p2, p3) -> float:
    """The dihedral angle (radians) of four points, with the sign OpenMM gives it."""
    b0, b1, b2 = np.subtract(p1, p0), np.subtract(p2, p1), np.subtract(p3, p2)
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return float(math.atan2(np.dot(np.cross(n1, n2), b1) / np.linalg.norm(b1), np.dot(n1, n2)))


def on_a_line(p0, p1, p2) -> bool:
    """Whether three points lie on a line, by the level ``LINE_COS`` of the cosine of the angle at ``p1``."""
    a, b = np.subtract(p0, p1), np.subtract(p2, p1)
    return abs(float(np.dot(a, b))) > LINE_COS * float(np.linalg.norm(a) * np.linalg.norm(b))


def end_terms(end: str, bonds, core, dummies, angles=(), torsions=(), positions=None,
              physical_positions=None) -> EndTerms:
    """The junctions at one end and what the rule does to the terms of its dummies.

    ``bonds``: the bonded pairs of the ligand the dummies belong to; ``core``: the atoms both ligands have;
    ``dummies``: the atoms of that ligand the other does not have (one numbering for all). ``angles``: the atoms
    ``(i, j, m)`` of its angle terms with a dummy; ``torsions``: the four atoms of its torsion terms with a dummy.
    ``positions``: the positions of the atoms of that ligand (by their number) in its input structure, for the
    minimum of the dihedral that anchors a dummy of a dual or triple junction; without them such junctions are left
    as they are. ``physical_positions``: those of the core atoms in the input structure of the other ligand, the
    one that is physical at this end; the two core atoms of the dihedral lie on a line with the bridge in neither.
    """
    core, dummies = set(core), set(dummies)
    neighbours: dict[int, set[int]] = {}
    for i, j in bonds:
        neighbours.setdefault(int(i), set()).add(int(j))
        neighbours.setdefault(int(j), set()).add(int(i))

    def in_order(atoms) -> list[int]:
        return sorted(atoms, key=lambda q: (-len(neighbours[q]), q))

    # the groups of dummies, and the core atoms each is bonded to
    group_of: dict[int, int] = {}
    bridges_of: dict[int, set[int]] = {}
    for start in sorted(dummies):
        if start in group_of:
            continue
        members, stack = {start}, [start]
        while stack:
            for j in neighbours.get(stack.pop(), ()):
                if j in dummies and j not in members:
                    members.add(j)
                    stack.append(j)
        for i in members:
            group_of[i] = start
        bridges_of[start] = {j for i in members for j in neighbours.get(i, ()) if j in core}

    out = EndTerms()
    of_bridge: dict[int, Junction] = {}
    for bridge in sorted(i for i in core if neighbours.get(i, set()) & dummies):
        on_bridge = tuple(sorted(neighbours[bridge] & dummies))
        physical = tuple(in_order(neighbours[bridge] & core))
        kind = KINDS.get(len(physical), f"{len(physical)} core neighbours")
        if not all(bridges_of[group_of[d]] == {bridge} for d in on_bridge):
            junction = Junction(end, bridge, on_bridge, physical, kind + ", dummies bonded to more than one core atom",
                                separated=False)
        elif kind == "terminal":
            beyond = in_order(neighbours[physical[0]] & core - {bridge})
            junction = Junction(end, bridge, on_bridge, physical, kind, separated=True,
                                kept_through=beyond[0] if beyond else None, removed_through=tuple(sorted(beyond[1:])))
        elif kind in ("dual", "triple"):
            # the dihedral that anchors a dummy bridge atom D: that of D, X and two core atoms on X, R (to which D
            # keeps its angle) and R' (from which its turn about the line X-R is counted). Of the pairs in the order
            # (most bonds, then number) the first that does not lie on a line with the bridge in either structure
            structures = [s for s in (positions, physical_positions) if s is not None]
            pairs = [] if positions is None else [
                pair for pair in itertools.combinations(physical, 2)
                if not any(on_a_line(s[pair[0]], s[bridge], s[pair[1]]) for s in structures)]
            if not pairs:
                why = ("no input structure" if positions is None
                       else "the core atoms on the bridge lie on a line with it")
                junction = Junction(end, bridge, on_bridge, physical, f"{kind}, {why}", separated=False)
            else:
                r, reference = pairs[0]
                minima = []
                for d in on_bridge:
                    at = dihedral(positions[reference], positions[r], positions[bridge], positions[d])
                    minima.append(math.degrees(at))
                    # K (1 + cos(phi - phase)) is lowest at phi = phase + 180 degrees
                    out.torsions_added.append(((reference, r, bridge, d), 1, at - math.pi, K_ANCHOR))
                junction = Junction(end, bridge, on_bridge, physical, kind, separated=True, kept_through=r,
                                    anchor=reference, anchored_at_deg=tuple(minima))
        else:
            junction = Junction(end, bridge, on_bridge, physical, kind, separated=False)
        of_bridge[bridge] = junction
    out.junctions = [of_bridge[b] for b in sorted(of_bridge)]

    # ---- the angles of a dummy bridge atom to the core atoms on the bridge: one is kept ---------------------------
    for k, (i, j, m) in enumerate(angles):
        junction = of_bridge.get(int(j))
        if junction is None or not junction.separated or junction.kind == "terminal":
            continue
        ends = {int(i), int(m)}
        if len(ends & dummies) == 1 and ends & core and not ends & {junction.kept_through}:
            out.angles_off.append(k)

    # ---- the torsions -------------------------------------------------------------------------------------------
    for k, atoms in enumerate(torsions):
        atoms = tuple(int(a) for a in atoms)
        mine, physical = [a for a in atoms if a in dummies], [a for a in atoms if a in core]
        groups = {group_of[a] for a in mine}
        if not groups or any(len(bridges_of[g]) != 1 for g in groups):
            continue                               # no dummy; or dummies bonded to more than one core atom: kept
        owners = {b for g in groups for b in bridges_of[g]}
        if not all(of_bridge[b].separated for b in owners):
            continue
        if len(owners) > 1:
            # dummies of two groups on two bridges (D1-X1-X2-D2): a term between two groups, whatever the junctions
            # are (review of the distributions of TYK2 ejm_55 -> ejm_54: it was kept, and tied the hydrogen that
            # appears on the nitrogen to the carbon that appears on the atom beside it)
            out.torsions_off.append(k)
            continue
        junction = of_bridge[next(iter(owners))]
        if junction.kind == "terminal":
            patterns = {(q, junction.core_neighbours[0], junction.bridge, d)
                        for q in junction.removed_through for d in junction.dummies}
            if atoms in patterns or atoms[::-1] in patterns:
                out.torsions_off.append(k)
        elif len(groups) > 1 or len(physical) == 3:
            # dummies of two groups; or a force-field dihedral or improper from the dummy bridge atom into the
            # physical part, in whose place the one added dihedral anchors it
            out.torsions_off.append(k)
        elif len(physical) == 2 and set(physical) != {junction.bridge, junction.kept_through}:
            # a dihedral of a dummy behind the dummy bridge atom that ends at another core atom than R
            out.torsions_off.append(k)
    return out
